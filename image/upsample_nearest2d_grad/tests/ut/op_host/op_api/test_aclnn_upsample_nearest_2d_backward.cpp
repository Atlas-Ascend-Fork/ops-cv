/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <limits>
#include <vector>
#include "gtest/gtest.h"

#include "../../../../op_host/op_api/aclnn_upsample_nearest_2d_backward.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_upsample_nearest_2d_backward_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "upsample_nearest_2d_backward_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "upsample_nearest_2d_backward_test TearDown" << endl; }
};

TEST_F(l2_upsample_nearest_2d_backward_test, case_float_normal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_float16_normal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_float_normal_NHWC)
{
    auto grad_out_desc = TensorDesc({2, 6, 20, 2}, ACL_FLOAT, ACL_FORMAT_NHWC);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 3, 5, 2};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 3, 5, 2}, ACL_FLOAT, ACL_FORMAT_NHWC);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_normal_NHWC_scales)
{
    auto grad_out_desc = TensorDesc({2, 4, 4, 3}, ACL_FLOAT, ACL_FORMAT_NHWC);
    vector<int64_t> output_size = {4, 4};
    vector<int64_t> input_size = {2, 8, 8, 3};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 2.0;
    auto grad_input_desc = TensorDesc({2, 8, 8, 3}, ACL_FLOAT, ACL_FORMAT_NHWC);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_normal_NHWC_scales_h_only)
{
    auto grad_out_desc = TensorDesc({2, 4, 4, 3}, ACL_FLOAT, ACL_FORMAT_NHWC);
    vector<int64_t> output_size = {4, 4};
    vector<int64_t> input_size = {2, 8, 4, 3};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 0.0;
    auto grad_input_desc = TensorDesc({2, 8, 4, 3}, ACL_FLOAT, ACL_FORMAT_NHWC);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_invalid_dtype_abnormal)
{
    vector<aclDataType> ValidList = {ACL_UINT8, ACL_INT8,   ACL_INT16,     ACL_INT32,     ACL_INT64,
                                     ACL_BOOL,  ACL_STRING, ACL_COMPLEX64, ACL_COMPLEX128};
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    int length = ValidList.size();

    for (int i = 0; i < length; i++) {
        auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ValidList[i], ACL_FORMAT_NCHW);
        auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ValidList[i], ACL_FORMAT_NCHW);
        auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                            INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                            OUTPUT(grad_input_desc));

        uint64_t workspace_size = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
        EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_shape_0_2_6_10_normal)
{
    auto grad_out_desc = TensorDesc({0, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {0, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({0, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_shape_2_0_6_10_normal)
{
    auto grad_out_desc = TensorDesc({2, 0, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 0, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 0, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_shape_2_2_0_10_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 0, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {0, 10};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_shape_2_2_4_0_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 0}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 0};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_1d_abnormal)
{
    auto grad_out_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_2d_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_5d_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_grad_out_nullptr_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT((aclTensor*)nullptr, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_output_size_nullptr_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, (aclIntArray*)nullptr, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_input_size_nullptr_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, (aclIntArray*)nullptr, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_float_float16_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// gradInput 的 H/W 与 inputSize 不一致：应返回 161002，而不是走到 l0 内部报错
TEST_F(l2_upsample_nearest_2d_backward_test, case_grad_input_hw_mismatch_input_size_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 4, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// gradInput 为 5 维：应返回 161002
TEST_F(l2_upsample_nearest_2d_backward_test, case_grad_input_5d_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({1, 2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// NHWC 布局下 gradInput 的 H/W 与 inputSize（N,H,W,C）一致：应通过参数校验
TEST_F(l2_upsample_nearest_2d_backward_test, case_grad_input_nhwc_consistent_normal)
{
    auto grad_out_desc = TensorDesc({2, 6, 20, 2}, ACL_FLOAT, ACL_FORMAT_NHWC);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 3, 5, 2};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 3, 5, 2}, ACL_FLOAT, ACL_FORMAT_NHWC);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_output_size_3_4_5_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {3, 6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_output_size_0_5_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {0, 10};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_input_size_2_3_5_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_input_size_2_2_3_0_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 0};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 0}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_nc_diff_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {4, 1, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({4, 1, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_hw_diff_abnormal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {4, 10};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float16_normal)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 20}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 20};
    vector<int64_t> input_size = {2, 2, 3, 5};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 4.0;
    auto grad_input_desc = TensorDesc({2, 2, 3, 5}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_scales_h)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 10};
    vector<int64_t> input_size = {2, 2, 6, 10};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 0.0;
    const double_t scales_w = 1.0;
    auto grad_input_desc = TensorDesc({2, 2, 6, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_scales_w)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 10};
    vector<int64_t> input_size = {2, 2, 6, 10};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 1.0;
    const double_t scales_w = 0.0;
    auto grad_input_desc = TensorDesc({2, 2, 6, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_big_n_c)
{
    auto grad_out_desc = TensorDesc({10, 40, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {1, 1};
    vector<int64_t> input_size = {10, 40, 1, 1};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 1.0;
    const double_t scales_w = 1.0;
    auto grad_input_desc = TensorDesc({10, 40, 1, 1}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_big_h)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 35}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 35};
    vector<int64_t> input_size = {2, 2, 6, 35};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 1.0;
    const double_t scales_w = 1.0;
    auto grad_input_desc = TensorDesc({2, 2, 6, 35}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_scale_invalid)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 10};
    vector<int64_t> input_size = {2, 2, 6, 10};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 2.0;
    auto grad_input_desc = TensorDesc({2, 2, 6, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, case_float_normal_2)
{
    auto grad_out_desc = TensorDesc({1, 1, 20, 40}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {20, 40};
    vector<int64_t> input_size = {1, 1, 20, 40};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 1.0;
    const double_t scales_w = 1.0;
    auto grad_input_desc = TensorDesc({1, 1, 20, 40}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_normal_NHWC_1)
{
    auto grad_out_desc = TensorDesc({1, 20, 40, 1}, ACL_FLOAT, ACL_FORMAT_NHWC);
    vector<int64_t> output_size = {20, 40};
    vector<int64_t> input_size = {1, 10, 20, 1};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 2.0;
    auto grad_input_desc = TensorDesc({1, 10, 20, 1}, ACL_FLOAT, ACL_FORMAT_NHWC);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_normal_NHWC_2)
{
    auto grad_out_desc = TensorDesc({1, 20, 40, 1}, ACL_FLOAT16, ACL_FORMAT_NHWC);
    vector<int64_t> output_size = {20, 40};
    vector<int64_t> input_size = {1, 10, 20, 1};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 2.0;
    const double_t scales_w = 2.0;
    auto grad_input_desc = TensorDesc({1, 10, 20, 1}, ACL_FLOAT16, ACL_FORMAT_NHWC);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_upsample_nearest_2d_backward_test, ascend910B2_case_float_size)
{
    auto grad_out_desc = TensorDesc({2, 2, 6, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 10};
    vector<int64_t> input_size = {2, 2, 6, 10};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 0.0;
    const double_t scales_w = 0.0;
    auto grad_input_desc = TensorDesc({2, 2, 6, 10}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// scalesH为+Inf（issue #1728）：950 上 scales 直接传给 kernel，非有限值静默产出错误梯度，第一段应返回 161002
TEST_F(l2_upsample_nearest_2d_backward_test, ascend950_case_scales_h_infinity)
{
    SetPlatformSocVersion(SocVersion::ASCEND950);
    auto grad_out_desc = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 6};
    vector<int64_t> input_size = {1, 1, 4, 4};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = std::numeric_limits<double_t>::infinity();
    const double_t scales_w = 0.0;
    auto grad_input_desc = TensorDesc({1, 1, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    SetPlatformSocVersion(SocVersion::ASCEND910B);
}

// scalesW为+Inf（issue #1728）：H/W 两轴均应第一段返回 161002
TEST_F(l2_upsample_nearest_2d_backward_test, ascend950_case_scales_w_infinity)
{
    SetPlatformSocVersion(SocVersion::ASCEND950);
    auto grad_out_desc = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 6};
    vector<int64_t> input_size = {1, 1, 4, 4};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 0.0;
    const double_t scales_w = std::numeric_limits<double_t>::infinity();
    auto grad_input_desc = TensorDesc({1, 1, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    SetPlatformSocVersion(SocVersion::ASCEND910B);
}

// scales为NaN（issue #1728）：与兄弟接口口径一致，非有限值统一第一段拒绝
TEST_F(l2_upsample_nearest_2d_backward_test, ascend950_case_scales_nan)
{
    SetPlatformSocVersion(SocVersion::ASCEND950);
    auto grad_out_desc = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 6};
    vector<int64_t> input_size = {1, 1, 4, 4};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = std::numeric_limits<double_t>::quiet_NaN();
    const double_t scales_w = 0.0;
    auto grad_input_desc = TensorDesc({1, 1, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    SetPlatformSocVersion(SocVersion::ASCEND910B);
}

// 自洽scales=1.5（issue #1728 对照组）：floor(4*1.5)=6，合法路径不受影响
TEST_F(l2_upsample_nearest_2d_backward_test, ascend950_case_scales_self_consistent)
{
    SetPlatformSocVersion(SocVersion::ASCEND950);
    auto grad_out_desc = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 6};
    vector<int64_t> input_size = {1, 1, 4, 4};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 1.5;
    const double_t scales_w = 1.5;
    auto grad_input_desc = TensorDesc({1, 1, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    SetPlatformSocVersion(SocVersion::ASCEND910B);
}

// scales未设置（issue #1728 对照组）：按shape比值推导，合法路径不受影响
TEST_F(l2_upsample_nearest_2d_backward_test, ascend950_case_scales_unset)
{
    SetPlatformSocVersion(SocVersion::ASCEND950);
    auto grad_out_desc = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 6};
    vector<int64_t> input_size = {1, 1, 4, 4};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 0.0;
    const double_t scales_w = 0.0;
    auto grad_input_desc = TensorDesc({1, 1, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    SetPlatformSocVersion(SocVersion::ASCEND910B);
}

// 950平台：double 有限但超出 float 最大值（1e39），窄化后溢出为 inf，应拒绝
TEST_F(l2_upsample_nearest_2d_backward_test, ascend950_case_scales_float_overflow)
{
    SetPlatformSocVersion(SocVersion::ASCEND950);
    auto grad_out_desc = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    vector<int64_t> output_size = {6, 6};
    vector<int64_t> input_size = {1, 1, 4, 4};
    auto output_size_desc = IntArrayDesc(output_size);
    auto input_size_desc = IntArrayDesc(input_size);
    const double_t scales_h = 1e39;
    const double_t scales_w = 1.5;
    auto grad_input_desc = TensorDesc({1, 1, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnUpsampleNearest2dBackward,
                        INPUT(grad_out_desc, output_size_desc, input_size_desc, scales_h, scales_w),
                        OUTPUT(grad_input_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    SetPlatformSocVersion(SocVersion::ASCEND910B);
}
