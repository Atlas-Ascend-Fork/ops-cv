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
#include <iostream>
#include <string>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

using namespace ge;
using namespace gert;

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

class PasteSubImgInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "PasteSubImgInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "PasteSubImgInfershape TearDown" << std::endl; }
};

// 常规场景：输出shape透传combine_img（第3个输入）
TEST_F(PasteSubImgInfershape, paste_sub_img_infershape_test_1)
{
    gert::InfershapeContextPara infershapeContextPara("PasteSubImg",
                                                      {
                                                          {{{4, 16, 3}, {4, 16, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{64, 64, 3}, {64, 64, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64, 64, 3},
    };
    errmsg_test::ClearErrorMessages();
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
    errmsg_test::ExpectNoError();
}

// 输出 shape 缓冲区缺失（CANN 框架提供内容为空）：host 侧内部失败，InferShape 以 GRAPH_FAILED 退出并上报内部错误码
// EZ9999 构造方式：outputInstanceNum={0} 时 context 构建成功且 GetOutputShape(0) 为空（NodeIoNum(n, 0) 会构建出空
// context）
TEST_F(PasteSubImgInfershape, paste_sub_img_infershape_output_shape_missing_reports_inner_code)
{
    gert::InfershapeContextPara infershapeContextPara("PasteSubImg",
                                                      {
                                                          {{{4, 16, 3}, {4, 16, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{64, 64, 3}, {64, 64, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {}, {1, 1, 1, 1}, {0});
    errmsg_test::ClearErrorMessages();
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
    errmsg_test::ExpectFirstError("EZ9999", "GetOutputShape(0) is null");
}

// 部分未知shape（-1）场景：输出透传combine_img
TEST_F(PasteSubImgInfershape, paste_sub_img_infershape_partial_unknown)
{
    gert::InfershapeContextPara infershapeContextPara("PasteSubImg",
                                                      {
                                                          {{{4, -1, 3}, {4, -1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{64, -1, 3}, {64, -1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64, -1, 3},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 全未知shape（-1）场景
TEST_F(PasteSubImgInfershape, paste_sub_img_infershape_all_unknown_dim)
{
    gert::InfershapeContextPara infershapeContextPara("PasteSubImg",
                                                      {
                                                          {{{-1, -1, -1}, {-1, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{-1, -1, -1}, {-1, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, -1, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 未知rank（-2）场景：combine_img为-2时输出-2
TEST_F(PasteSubImgInfershape, paste_sub_img_infershape_combine_unknown_rank)
{
    gert::InfershapeContextPara infershapeContextPara("PasteSubImg",
                                                      {
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-2},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 与rt1.0一致：patch_img为-2而combine已知时，跳过patch校验，输出combine的shape
TEST_F(PasteSubImgInfershape, paste_sub_img_infershape_patch_unknown_rank)
{
    gert::InfershapeContextPara infershapeContextPara("PasteSubImg",
                                                      {
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{64, 64, 3}, {64, 64, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64, 64, 3},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 与rt1.0一致：coord长度未知（-1）时跳过长度校验，输出combine的shape
TEST_F(PasteSubImgInfershape, paste_sub_img_infershape_coord_unknown_dim)
{
    gert::InfershapeContextPara infershapeContextPara("PasteSubImg",
                                                      {
                                                          {{{4, 16, 3}, {4, 16, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-1}, {-1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{-1}, {-1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{64, 64, 3}, {64, 64, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64, 64, 3},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// patch为未知rank但combine非3D时必须报错（combine的3D校验无条件）；属于用户输入错误，上报用户段正式错误码 EZ0012
TEST_F(PasteSubImgInfershape, paste_sub_img_infershape_patch_unknown_rank_combine_invalid_rank)
{
    gert::InfershapeContextPara infershapeContextPara("PasteSubImg",
                                                      {
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{64, 64}, {64, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    errmsg_test::ClearErrorMessages();
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
    errmsg_test::ExpectFirstError("EZ0012", "Parameter combine_img of PasteSubImg has incorrect shape dim");
}
