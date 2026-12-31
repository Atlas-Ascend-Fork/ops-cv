/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../../op_api/aclnn_roi_align_v2.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"

namespace {
class RoiAlignV2BatchIndices : public testing::Test {
protected:
    void TearDown() override { op::SetPlatformSocVersion(originalSoc_); }

    aclnnStatus GetWorkspaceSize(aclDataType dtype, int64_t samplingRatio, bool aligned)
    {
        auto self = TensorDesc({2, 4, 8, 8}, dtype, ACL_FORMAT_NCHW);
        auto boxes = TensorDesc({3, 5}, dtype, ACL_FORMAT_ND);
        auto out = TensorDesc({3, 4, 2, 3}, dtype, ACL_FORMAT_NCHW);
        auto ut = OP_API_UT(aclnnRoiAlignV2, INPUT(self, boxes, 2, 3, 1.0f, samplingRatio, aligned), OUTPUT(out));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    }

private:
    const op::SocVersion originalSoc_ = op::GetCurrentPlatformInfo().GetSocVersion();
};

TEST_F(RoiAlignV2BatchIndices, Ascend950ImplicitBatchWorkspace)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    ASSERT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), Ops::Base::DAV_3510);
    EXPECT_EQ(GetWorkspaceSize(ACL_FLOAT, 0, true), ACLNN_SUCCESS);
}

TEST_F(RoiAlignV2BatchIndices, Ascend310NExplicitBatchWorkspace)
{
    // The UT platform maps ASCEND310N to DAV_9202, a non-3510 RegBase target.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND310N);
    ASSERT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), Ops::Base::DAV_9202);
    EXPECT_EQ(GetWorkspaceSize(ACL_FLOAT16, 2, false), ACLNN_SUCCESS);
}
} // namespace
