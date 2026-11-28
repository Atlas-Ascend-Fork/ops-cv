/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <limits>
#include "gtest/gtest.h"

#include "../../../../op_api/aclnn_roi_align.h"
#include "../../../../op_api/aclnn_roi_align_v2.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

class l2_roi_align_attr_range_test : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

// 非法attr：outputHeight 为 0（out 形状同步为 0，确保命中属性校验而非 shape 校验）
TEST_F(l2_roi_align_attr_range_test, case_attr_invalid_output_height_zero)
{
    auto self = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto rois = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto batchIndices = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 0, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnRoiAlign, INPUT(self, rois, batchIndices, "avg", 0, 3, 2, 0.25f), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 非法attr：outputWidth 为 0
TEST_F(l2_roi_align_attr_range_test, case_attr_invalid_output_width_zero)
{
    auto self = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto rois = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto batchIndices = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 3, 0}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnRoiAlign, INPUT(self, rois, batchIndices, "avg", 3, 0, 2, 0.25f), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 非法attr：samplingRatio 超过上界 46340（floor(sqrt(INT32_MAX))）
TEST_F(l2_roi_align_attr_range_test, case_attr_invalid_sampling_ratio_over_upper_bound)
{
    auto self = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto rois = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto batchIndices = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnRoiAlign, INPUT(self, rois, batchIndices, "avg", 3, 3, 46341, 0.25f), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 非法attr：samplingRatio 为 INT32_MAX
TEST_F(l2_roi_align_attr_range_test, case_attr_invalid_sampling_ratio_int32_max)
{
    auto self = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto rois = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto batchIndices = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnRoiAlign,
                        INPUT(self, rois, batchIndices, "avg", 3, 3, std::numeric_limits<int32_t>::max(), 0.25f),
                        OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// V2 非法attr：pooledHeight 为 0
TEST_F(l2_roi_align_attr_range_test, case_v2_attr_invalid_pooled_height_zero)
{
    auto self = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto boxes = TensorDesc({1, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 0, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnRoiAlignV2, INPUT(self, boxes, 0, 3, 0.25f, 2, false), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// V2 非法attr：pooledWidth 为 0
TEST_F(l2_roi_align_attr_range_test, case_v2_attr_invalid_pooled_width_zero)
{
    auto self = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto boxes = TensorDesc({1, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 3, 0}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnRoiAlignV2, INPUT(self, boxes, 3, 0, 0.25f, 2, false), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// V2 非法attr：samplingRatio 超过上界 46340
TEST_F(l2_roi_align_attr_range_test, case_v2_attr_invalid_sampling_ratio_over_upper_bound)
{
    auto self = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto boxes = TensorDesc({1, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnRoiAlignV2, INPUT(self, boxes, 3, 3, 0.25f, 46341, false), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// V2 非法attr：samplingRatio 为 INT64_MAX
TEST_F(l2_roi_align_attr_range_test, case_v2_attr_invalid_sampling_ratio_int64_max)
{
    auto self = TensorDesc({1, 1, 6, 6}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto boxes = TensorDesc({1, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnRoiAlignV2, INPUT(self, boxes, 3, 3, 0.25f, std::numeric_limits<int64_t>::max(), false),
                        OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
