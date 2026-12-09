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
 * \file test_sync_resize_bilinear_v2_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class SyncResizeBilinearV2Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SyncResizeBilinearV2Infershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SyncResizeBilinearV2Infershape TearDown" << std::endl; }
};

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_infer_test_1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{-1, -1, -1, 5}, {-1, -1, -1, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— 动态 NHWC：N/H/W 保持动态、
            // C=5 保留（size 非 const 时 y 的 H/W 置 -1）
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, -1, -1, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_infer_test_2)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{-1, -1, -1, -1}, {-1, -1, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— 全动态 NCHW 透传（size 非
            // const 时 y 的 H/W 置 -1）
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, -1, -1, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_static_shape_nchw)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— 静态 NCHW：N=3/C=5 保留，
            // H/W 因 size 非 const 置 -1（H/W 由 size 张量决定，无法静态推理）
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, -1, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_static_shape_nhwc)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{-1, 5, 16, 16}, {-1, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— NHWC 部分静态：C=16 保留，
            // H/W 因 size 非 const 置 -1
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, -1, -1, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_dy_shape_with_value_nhwc)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— 静态 N=3/C=16 保留，H/W
            // 因 size 非 const 置 -1（静态输入的 H=5/W=16 不透传到 y）
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, -1, -1, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_unknownrangk_nhwc)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— unknown rank（-2）输出
            // 4D 全动态形状
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, -1, -1, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_const_size)
{
    std::vector<int32_t> size_data = {2, 2};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— const size 张量（isConst 注入
            // [2,2]）驱动 y 的 H/W=2（ValueDepend 推理），N/C 保持动态
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, 2, 2, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_unsupported_input_format)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— x 格式 ND 被拒绝（仅支持
            // NCHW/NHWC，infershape 层校验）
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_fail_case1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{1, 1, 1}, {1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— 3D 输入被拒绝（必须 4D，
            // infershape 层校验）
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_fail_case2)
{
    std::vector<int32_t> size_data = {2, 2};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            // 属性按 def 6 属性序传入（def 无 dtype/scales 属性）：split_size 属性优先、无效回退 size 张量；
            // dtype 收窄约束在 def 层，本 UT 验证形状推理 —— size 张量 dtype 为 int64
            // 被拒绝（size 仅支持 int32，infershape 层校验）
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// ========================= 迭代三 A2 全覆盖 UT：infershape 分支补全 =========================

// fail：size 张量元素个数 != 2（GetSizeValueFor2D 的 size_num == 2 校验分支）
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_fail_size_num_not_2)
{
    std::vector<int32_t> size_data = {2, 2, 2};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{3}, {3}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            // size 为 const int32 张量但元素个数为 3（!= 2），infershape 校验失败
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// const size 张量 + 静态 NCHW 输入：y 的 H/W 由 const size 值 [4,6] 推导，N/C 保持，
// 覆盖 GetSizeValueFor2D 的 int32 读值路径（静态 NCHW 分支）
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_const_size_static_nchw)
{
    std::vector<int32_t> size_data = {4, 6};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 4, 6},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// fail：const size 张量取值为负（GetSizeValueFor2D 的 output_h/output_w >= 0 校验分支）
// 与「对齐内置旧版语义：size < 0 为非法输入 → host 校验失败」一致；size == 0 合法（见下方用例）
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_fail_size_negative)
{
    std::vector<int32_t> size_data = {-1, 4};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            // const int32 size=[-1,4]，H 取值为负，infershape 校验失败
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// 合法退化：const size=[0,4]（H 维为 0），y 的 H 维置 0（空张量），infershape 成功
// 对齐内置旧版语义：size 某维 == 0 为合法退化，输出该维为 0 的空张量
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_const_size_zero_h)
{
    std::vector<int32_t> size_data = {0, 4};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 0, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 合法退化：const size=[0,0]，y 的 H/W 均为 0（空张量），infershape 成功
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_const_size_zero_zero)
{
    std::vector<int32_t> size_data = {0, 0};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 0, 0},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 合法退化：NHWC const size=[0,0]，y = (N,0,0,C)（空张量），infershape 成功
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_const_size_zero_zero_nhwc)
{
    std::vector<int32_t> size_data = {0, 0};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 16, 16, 5}, {3, 16, 16, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 0, 0, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// fail：输入 x 的 H/W 维为 0（ResizeInfershapeFor2D 的 H/W 非零校验分支）
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_fail_input_hw_zero)
{
    std::vector<int32_t> size_data = {4, 6};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 0, 16}, {3, 5, 0, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            // x 的 H 维为 0，infershape 层校验失败
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// =================== 迭代四：split_size 驱动 y 形状（sync 分片局部输出） ===================
// 修复图模式「InferShape 只读 size → dst_start_w>0 分片被 tiling deterministic reject」：
// y 的 H/W split_size 属性（2 元素）优先，缺省/无效回退 size 张量（与基线
// InferShape4SyncResizeBilinearV2 读 attr 1、golden/tiling/st 口径一致）。

// split_size 有效 + size 非 const：y 的 H/W 取 split_size（NCHW），size tensor
// 非 const 推 -1/-1 的旧路径不再生效（核心修复分支）
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_split_size_nchw)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({4, 6})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 4, 6},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// split_size 有效 + size 非 const：NHWC 下 y=(N, splitH, splitW, C)
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_split_size_nhwc)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 16, 16, 5}, {3, 16, 16, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({8, 8})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 8, 8, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// split_size 优先于 const size 张量：size=[8,100]（全局）、split_size=[8,8]（局部窗口，
// 对应 ST sync_v2_output_shard_offset 的 dst_start_w=5），y 取 split_size 而非全局 size
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_split_size_overrides_const_size)
{
    std::vector<int32_t> size_data = {8, 100};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({8, 8})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 8, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// split_size invalid（元素个数 != 2）→ 回退 const size 张量：y 取 size=[4,6]
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_split_size_invalid_fallback_size)
{
    std::vector<int32_t> size_data = {4, 6};
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({4, 6, 8})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 4, 6},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// fail：split_size 取值为负（GetSplitSizeFor2D 的 output_h/output_w >= 0 校验分支），
// 与 size < 0 非法的既有口径一致
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_fail_split_size_negative)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({-1, 4})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// 合法退化：split_size=[0,0] → y 的 H/W=0（空张量），infershape
// 成功（对齐 golden「split_size 有效(2 元素) → y=[n,c,splitH,splitW]」口径）
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_split_size_zero_zero)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{3, 5, 16, 16}, {3, 5, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 0, 0},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// unknown rank（-2）+ split_size 有效：输出 4D，H/W 取 split_size，N/C 保持 -1
TEST_F(SyncResizeBilinearV2Infershape, sync_resize_bilinear_v2_split_size_unknown_rank)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({8, 8})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, 8, 8, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
