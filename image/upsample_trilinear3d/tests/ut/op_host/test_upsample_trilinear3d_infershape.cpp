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

#include <vector>

#include "any_value.h"
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {

// x: 5-D, attrs: output_size (ListInt) / scales (ListFloat); y: 5-D
void ExpectShape(const gert::StorageShape& xShape, const std::vector<int64_t>& outputSize,
                 const std::vector<float>& scales, ge::graphStatus expectedStatus,
                 const std::vector<std::vector<int64_t>>& expectedShapes = {})
{
    gert::InfershapeContextPara context(
        "UpsampleTrilinear3d", {{xShape, ge::DT_FLOAT, ge::FORMAT_ND}}, {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("output_size",
                                             Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(outputSize)),
         gert::InfershapeContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>(scales))});
    ExecuteTestCase(context, expectedStatus, expectedShapes);
}

} // namespace

// ===== output_size mode =====

TEST(UpsampleTrilinear3dInfershape, infers_static_shape_with_output_size)
{
    ExpectShape({{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, {8, 10, 12}, {}, ge::GRAPH_SUCCESS, {{2, 3, 8, 10, 12}});
}

TEST(UpsampleTrilinear3dInfershape, infers_shape_with_partial_output_size)
{
    // output_size only replaces D/H/W; batch/channel dims pass through
    ExpectShape({{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}}, {3, 3, 3}, {}, ge::GRAPH_SUCCESS, {{1, 1, 3, 3, 3}});
}

// ===== scales mode =====

TEST(UpsampleTrilinear3dInfershape, infers_static_shape_with_scales)
{
    // dims become dim * scale (float product truncated to int64 by gert SetDim)
    ExpectShape({{2, 3, 2, 2, 2}, {2, 3, 2, 2, 2}}, {}, {1.5f, 2.0f, 2.5f}, ge::GRAPH_SUCCESS, {{2, 3, 3, 4, 5}});
}

// ===== 校验失败路径 =====

TEST(UpsampleTrilinear3dInfershape, rejects_x_rank_not_5)
{
    ExpectShape({{2, 4, 5, 6}, {2, 4, 5, 6}}, {8, 10, 12}, {}, ge::GRAPH_FAILED);
}

TEST(UpsampleTrilinear3dInfershape, rejects_output_size_element_count_not_3)
{
    ExpectShape({{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, {8, 10}, {}, ge::GRAPH_FAILED);
}

TEST(UpsampleTrilinear3dInfershape, rejects_scales_element_count_not_3)
{
    ExpectShape({{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, {}, {1.5f, 2.0f}, ge::GRAPH_FAILED);
}

TEST(UpsampleTrilinear3dInfershape, rejects_both_output_size_and_scales)
{
    ExpectShape({{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, {8, 10, 12}, {1.5f, 2.0f, 2.5f}, ge::GRAPH_FAILED);
}

TEST(UpsampleTrilinear3dInfershape, rejects_both_empty)
{
    ExpectShape({{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, {}, {}, ge::GRAPH_FAILED);
}
