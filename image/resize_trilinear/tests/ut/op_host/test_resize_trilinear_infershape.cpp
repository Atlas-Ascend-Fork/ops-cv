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

#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {

// x: 5-D NCDHW/NDHWC, size: const int32 {new_d, new_h, new_w}, y: 5-D
// sizeVal: if non-null, size is const with these values; if null, size is non-const
void ExpectShape(const gert::StorageShape& xShape, ge::Format xFormat, const int32_t* sizeVal,
                 const gert::StorageShape& sizeShape, ge::DataType sizeDtype, ge::graphStatus expectedStatus,
                 const std::vector<std::vector<int64_t>>& expectedShapes = {})
{
    gert::InfershapeContextPara context("ResizeTrilinear",
                                        {{xShape, ge::DT_FLOAT, xFormat},
                                         {sizeShape, sizeDtype, ge::FORMAT_ND, sizeVal != nullptr,
                                          const_cast<void*>(static_cast<const void*>(sizeVal))}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, expectedStatus, expectedShapes);
}

} // namespace

// ===== 正常路径：const size 读值推导输出（NCDHW） =====

TEST(ResizeTrilinearInfershape, infers_static_shape_with_const_size_ncdhw)
{
    const int32_t size[] = {8, 128, 128};
    ExpectShape({{2, 32, 4, 64, 64}, {2, 32, 4, 64, 64}}, ge::FORMAT_NCDHW, size, {{3}, {3}}, ge::DT_INT32,
                ge::GRAPH_SUCCESS, {{2, 32, 8, 128, 128}});
}

TEST(ResizeTrilinearInfershape, rejects_unsupported_format)
{
    // Aligned with canndev semantics, only [NCDHW, NDHWC] are supported; any other
    // format (NCHW here) is rejected before shape inference.
    const int32_t size[] = {5, 6, 7};
    ExpectShape({{2, 4, 32, 64, 64}, {2, 4, 32, 64, 64}}, ge::FORMAT_NCHW, size, {{3}, {3}}, ge::DT_INT32,
                ge::GRAPH_FAILED);
}

// ===== 非 const size / 未知 rank 处理 =====

TEST(ResizeTrilinearInfershape, size_non_const_keeps_output_unknown_ncdhw)
{
    ExpectShape({{2, 32, 4, 64, 64}, {2, 32, 4, 64, 64}}, ge::FORMAT_NCDHW, nullptr, {{3}, {3}}, ge::DT_INT32,
                ge::GRAPH_SUCCESS, {{2, 32, -1, -1, -1}});
}

TEST(ResizeTrilinearInfershape, x_unknown_rank_sets_all_unknown)
{
    const int32_t size[] = {8, 128, 128};
    ExpectShape({{-2}, {-2}}, ge::FORMAT_NCDHW, size, {{3}, {3}}, ge::DT_INT32, ge::GRAPH_SUCCESS,
                {{-1, -1, 8, 128, 128}});
}

// ===== 校验失败路径 =====

TEST(ResizeTrilinearInfershape, rejects_x_rank_not_5)
{
    const int32_t size[] = {8, 128, 128};
    ExpectShape({{2, 4, 64, 64}, {2, 4, 64, 64}}, ge::FORMAT_NCDHW, size, {{3}, {3}}, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(ResizeTrilinearInfershape, rejects_size_element_count_not_3)
{
    const int32_t size[] = {8, 128};
    ExpectShape({{2, 32, 4, 64, 64}, {2, 32, 4, 64, 64}}, ge::FORMAT_NCDHW, size, {{2}, {2}}, ge::DT_INT32,
                ge::GRAPH_FAILED);
}

TEST(ResizeTrilinearInfershape, rejects_size_dtype_not_int32)
{
    const int32_t size[] = {8, 128, 128};
    ExpectShape({{2, 32, 4, 64, 64}, {2, 32, 4, 64, 64}}, ge::FORMAT_NCDHW, size, {{3}, {3}}, ge::DT_INT64,
                ge::GRAPH_FAILED);
}
