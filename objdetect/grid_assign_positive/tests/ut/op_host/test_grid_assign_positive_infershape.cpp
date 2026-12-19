/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <vector>

#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {

constexpr const char* kOpName = "GridAssignPositive";

gert::InfershapeContextPara MakePara(int64_t k, int64_t n, ge::DataType mainDtype = ge::DT_FLOAT)
{
    return gert::InfershapeContextPara(kOpName,
                                       {
                                           {{{n}, {n}}, mainDtype, ge::FORMAT_ND},
                                           {{{k, n}, {k, n}}, mainDtype, ge::FORMAT_ND},
                                           {{{n}, {n}}, ge::DT_UINT8, ge::FORMAT_ND},
                                           {{{n}, {n}}, mainDtype, ge::FORMAT_ND},
                                           {{{n}, {n}}, ge::DT_INT32, ge::FORMAT_ND},
                                           {{{k}, {k}}, mainDtype, ge::FORMAT_ND},
                                           {{{k}, {k}}, ge::DT_INT32, ge::FORMAT_ND},
                                           {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                       },
                                       {
                                           {{{}, {}}, mainDtype, ge::FORMAT_ND},
                                       });
}

class GridAssignPositiveInfershape : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

} // namespace

TEST_F(GridAssignPositiveInfershape, output_follows_assigned_gt_inds_fp32)
{
    auto para = MakePara(8, 100, ge::DT_FLOAT);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{100}});
}

TEST_F(GridAssignPositiveInfershape, output_follows_assigned_gt_inds_fp16)
{
    auto para = MakePara(64, 6300, ge::DT_FLOAT16);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{6300}});
}

TEST_F(GridAssignPositiveInfershape, output_follows_assigned_gt_inds_n2)
{
    auto para = MakePara(5, 2, ge::DT_FLOAT);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2}});
}

TEST_F(GridAssignPositiveInfershape, accepts_boundary_k255_n1)
{
    auto para = MakePara(255, 1, ge::DT_FLOAT);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1}});
}

TEST_F(GridAssignPositiveInfershape, accepts_dynamic_n)
{
    auto para = MakePara(8, -1, ge::DT_FLOAT);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{-1}});
}

TEST_F(GridAssignPositiveInfershape, rejects_overlaps_rank1)
{
    auto para = MakePara(8, 100, ge::DT_FLOAT);
    para.inputTensorDesc_[1] = gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_FLOAT,
                                                                              ge::FORMAT_ND);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(GridAssignPositiveInfershape, rejects_n_side_length_mismatch)
{
    auto para = MakePara(8, 100, ge::DT_FLOAT);
    para.inputTensorDesc_[3] = gert::InfershapeContextPara::TensorDescription({{64}, {64}}, ge::DT_FLOAT,
                                                                              ge::FORMAT_ND);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(GridAssignPositiveInfershape, rejects_k_side_length_mismatch)
{
    auto para = MakePara(8, 100, ge::DT_FLOAT);
    para.inputTensorDesc_[5] = gert::InfershapeContextPara::TensorDescription({{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(GridAssignPositiveInfershape, rejects_num_gts_shape)
{
    auto para = MakePara(8, 100, ge::DT_FLOAT);
    para.inputTensorDesc_[7] = gert::InfershapeContextPara::TensorDescription({{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(GridAssignPositiveInfershape, rejects_k_exceeds_255)
{
    auto para = MakePara(256, 100, ge::DT_FLOAT);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(GridAssignPositiveInfershape, rejects_empty_n)
{
    auto para = MakePara(8, 0, ge::DT_FLOAT);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(GridAssignPositiveInfershape, rejects_empty_k)
{
    auto para = MakePara(0, 100, ge::DT_FLOAT);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}
